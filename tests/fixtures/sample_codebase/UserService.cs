using System.Collections.Generic;
using MyApp.Repositories;
using MyApp.Models;

namespace MyApp.Services
{
    public class UserService : IUserService
    {
        private readonly IUserRepository _userRepository;

        public UserService(IUserRepository userRepository)
        {
            _userRepository = userRepository;
        }

        public User GetUser(int userId)
        {
            return _userRepository.FindById(userId);
        }

        public User CreateUser(string name, string email)
        {
            var existing = _userRepository.FindByEmail(email);
            if (existing != null)
                throw new ArgumentException($"Email already in use: {email}");
            return _userRepository.Save(new User { Name = name, Email = email });
        }

        public IEnumerable<User> ListUsers(int page = 1, int pageSize = 20)
        {
            return _userRepository.FindAll(offset: (page - 1) * pageSize, limit: pageSize);
        }
    }
}
